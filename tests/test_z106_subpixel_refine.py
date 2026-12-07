"""z106: the least-squares point-symmetry refinement finds a quadrant target's centre to a few hundredths of a pixel."""
import numpy as np

from rpp_studies.calibration import fiducials as FD


def _target(cx, cy, size=96, sigma=1.2, slope=(0.002, -0.001)):
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    a = np.arctan2(yy - cy, xx - cx) + 0.3
    img = np.where(np.sin(2 * a) > 0, 200.0, 40.0)
    r = np.hypot(xx - cx, yy - cy)
    img = np.where(r < 22, img, 120.0)
    from scipy.ndimage import gaussian_filter
    img = gaussian_filter(img, sigma) + 30 * (slope[0] * (xx - cx) + slope[1] * (yy - cy)) * 10
    return img.astype(np.float32)


def test_refine_recovers_subpixel_centre():
    rng = np.random.default_rng(1)
    errs = []
    for _ in range(10):
        cx, cy = 48 + rng.uniform(-0.5, 0.5), 47 + rng.uniform(-0.5, 0.5)
        g = _target(cx, cy) + rng.normal(0, 2.0, (96, 96)).astype(np.float32)
        r = FD.refine_point_symmetry(g, round(cx) + 0.3, round(cy) - 0.3, 1.0)
        assert r is not None
        errs.append(np.hypot(r["x"] - cx, r["y"] - cy))
    assert np.median(errs) < 0.05


def test_detect_target_lsq_flag():
    g = _target(48.37, 47.81)
    d0 = FD.detect_target(g, 48, 48, 1.0, search_full_px=4, refine=None)
    d1 = FD.detect_target(g, 48, 48, 1.0, search_full_px=4, refine="lsq")
    assert d0 is not None and d1 is not None and d1["method"] == "lsq"
    assert np.hypot(d1["x"] - 48.37, d1["y"] - 47.81) <= np.hypot(d0["x"] - 48.37, d0["y"] - 47.81) + 0.02
