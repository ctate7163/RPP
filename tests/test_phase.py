"""rover_photogrammetry.phase: the opposition effect and its correction (1.1.0)."""
import math

import numpy as np
import pytest

from rover_photogrammetry import phase as P


def test_the_curve_is_one_at_the_reference_and_falls_with_phase():
    g = np.array([5.0, 10.0, 20.0, 30.0, 60.0, 90.0, 140.0])
    for B0 in P.PHASE_MODEL["B0"]:
        f = P.phase_function(g, B0, direct=0.375)
        assert f[3] == pytest.approx(1.0) and np.all(np.diff(f[:6]) < 0) and f[6] == f[5]      # held beyond 90 deg
    f = P.phase_function(g, P.PHASE_MODEL["B0"][1], direct=0.375)                               # the fit's own sky
    assert f[1] == pytest.approx(1.272, abs=0.005) and f[5] == pytest.approx(0.736, abs=0.005)
    b, r = P.phase_function(5.0, P.PHASE_MODEL["B0"][2], 0.375), P.phase_function(5.0, P.PHASE_MODEL["B0"][0], 0.375)
    assert b > r                                                                               # stronger in blue


def test_a_dusty_sky_or_a_low_sun_weakens_the_surge():
    assert P.direct_share(None, 0.5) == 1.0 and P.direct_share(0.63, 0.538) == pytest.approx(0.375, abs=0.002)
    clear, dusty = (P.phase_function(8.0, 3.8, P.direct_share(t, 0.5)) for t in (0.3, 1.2))
    assert clear > dusty > 1.0
    assert P.phase_function(8.0, 3.8, 0.0) == pytest.approx(math.exp(P.PHASE_MODEL["c1"] * (8 - 30) / 100))   # no direct light: the slope alone


def test_the_phase_map_is_zero_at_the_antisolar_pixel():
    K = np.array([[1000.0, 0, 320], [0, 1000.0, 240], [0, 0, 1]])
    dist = np.zeros(5)
    u, v = 400.0, 300.0                                                    # the pixel that looks straight down-Sun
    ray = np.array([(u - 320) / 1000, (v - 240) / 1000, 1.0]); ray /= np.linalg.norm(ray)
    g = P.phase_map(K, dist, 640, 480, -ray)
    iy, ix = np.unravel_index(np.argmin(g), g.shape)
    assert g.shape == (480, 640) and g[300, 400] < 0.15 and abs(iy - 300) <= 2 and abs(ix - 400) <= 2
    want = math.degrees(math.acos(float(np.dot(ray, [(0 - 320) / 1000, (0 - 240) / 1000, 1.0]) / math.hypot((0 - 320) / 1000, (0 - 240) / 1000, 1.0))))
    assert g[0, 0] == pytest.approx(want, abs=0.02)
    gain = P.phase_gain(g, direct=0.4)
    assert gain.shape == (480, 640, 3) and gain[300, 400, 2] > gain[300, 400, 0] > 1.3
    half = P.phase_gain(g, direct=0.4, strength=0.5)
    assert np.allclose(half, np.sqrt(gain), rtol=1e-5)
    assert np.all(P.phase_gain(g, 0.4, strength=0.0) == 1.0)


def test_the_setting_is_off_by_default():
    from rover_photogrammetry.config import default_config
    r = default_config()["radiometry"]
    # 1.1.2 (Christian, 5 Dec 2026: "keeping the opposition out of the source 16 bit images and make it a post
    # correction"): off in the images a block is processed into; the strength stays for the display step
    assert r["apply_phase_correction"] is False and r["phase_strength"] == 0.5


def test_watson_has_its_own_balance_and_level():
    from rover_photogrammetry.config import default_config, validate_config
    c = default_config()
    assert c["color"]["white_balance_watson"] == [1.0, 1.08, 1.49] and c["color"]["brightness_by_family"]["S"] == 0.75
    assert c["color"]["white_balance_watson"][2] < c["color"]["white_balance_zcam"][2]      # WATSON is bluer before balance
    validate_config(c)
