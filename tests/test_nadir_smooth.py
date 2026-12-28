"""1.1.3 (11 Dec 2026, Sol0052): the unseen ground under the rover is one even tone, not the panorama's star."""
import numpy as np

from rover_photogrammetry.ibr import station_mesh as sm


def _star(n=257, r_patch=40):
    y, x = np.mgrid[0:n, 0:n] + 0.5 - n / 2.0
    ang = np.arctan2(y, x)
    rgb = np.full((n, n, 3), 100.0, np.float32)
    rgb += (40.0 * np.sign(np.sin(48 * ang)))[..., None]          # 48 radial spokes
    patch = np.hypot(x, y) < r_patch
    return rgb, patch


def test_the_patch_about_the_center_is_found_and_only_it():
    gap = np.zeros((101, 101), bool)
    gap[40:61, 40:61] = True                                   # under the rover
    gap[5:10, 5:10] = True                                     # a hollow elsewhere
    p = sm.nadir_patch(gap)
    assert p[50, 50] and p.sum() == 21 * 21 and not p[7, 7]
    gap2 = gap.copy()
    gap2[40:61, 40:61] = False
    assert not sm.nadir_patch(gap2).any()                      # the center seen: nothing to smooth


def test_the_star_becomes_an_even_tone_and_the_rim_stays():
    rgb, patch = _star()
    before = rgb[patch].std()
    rim = ~patch
    keep = rgb[rim].copy()
    rec = sm.smooth_nadir(rgb, patch)
    assert rec["texels"] == int(patch.sum())
    core = patch & (np.hypot(*(np.mgrid[0:257, 0:257] + 0.5 - 128.5)) < 25)
    assert rgb[core].std() < 0.1 * before                      # the spokes are gone in the middle
    assert np.array_equal(rgb[rim], keep)                      # the seen texels are not touched
