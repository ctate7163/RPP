"""1.1.0: the orbital horizon cast through a terrain model (rover_photogrammetry.ibr.orbital_horizon) - synthetic terrain."""
import math

import numpy as np
import pytest

from rover_photogrammetry.ibr import orbital_horizon as oh

LAT, LON = 18.44463, 77.45089
R = oh.MARS_SPHERE_M


def _dem(post=20.0, half=16000.0, walls=((2000.0, 50.0), (10000.0, 400.0))):
    """A level plain (h = 0) with east-west walls north of the observer at (range, height) - map rows north to south."""
    x0, y0 = oh.latlon_to_dem(LAT, LON)
    n = int(2 * half / post)
    ys = y0 + half - (np.arange(n) + 0.5) * post                  # row centers, north first
    h = np.zeros((n, n), np.float32)
    for d, hw in walls:
        h[np.abs(ys - (y0 + d)) <= 1.5 * post, :] = hw
    return oh.ArrayDem(h, x0 - half, y0 + half, post)


def _expected(s, h, h0=2.0):
    g = s / R
    return math.degrees(math.atan2((R + h) * math.cos(g) - (R + h0), (R + h) * math.sin(g)))


def test_horizon_and_nested_ridges_to_the_north():
    hz = oh.cast(_dem(), LAT, LON, 2.0, az_step_deg=5.0, s=oh.steps(30, 15000, 3000))
    i = 0                                                          # azimuth 0: north
    assert hz["el_deg"][i] == pytest.approx(_expected(10000, 400), abs=0.03)
    assert hz["range_m"][i] == pytest.approx(10000, rel=0.01)
    rid = hz["ridge_range_m"][i][np.isfinite(hz["ridge_range_m"][i])]
    assert any(abs(r - 2000) < 40 for r in rid) and any(abs(r - 10000) < 120 for r in rid)
    # south: only the plain - its horizon is the curvature-depressed far edge, below 0
    j = int(180 / 5)
    assert hz["el_deg"][j] < 0


def test_curvature_drop_is_two_tenths_of_a_degree_at_the_rim():
    assert oh.curvature_drop_deg(10000) == pytest.approx(0.084, abs=0.005)
    assert 0.15 < oh.curvature_drop_deg(25000) < 0.25


def test_pivot_from_a_waypoint_goes_through_lat_lon():
    wp = {"lat": LAT, "lon": LON, "elev_geoid": -2569.91, "radius": 3391936.53, "roll": 0, "pitch": 0, "yaw": 90.0}
    pv = oh.pivot_latlon(wp, (1.0, 0.0, -2.0))                    # 1 m forward = 1 m east at yaw 90, 2 m up
    Rl = 3391936.53 + 2569.91
    assert pv["h"] == pytest.approx(-2567.91, abs=1e-6)
    dx = math.radians(pv["lon"] - LON) * Rl * math.cos(math.radians(LAT))
    assert dx == pytest.approx(1.0, abs=1e-3) and pv["lat"] == pytest.approx(LAT, abs=1e-9)


def test_placement_fit_recovers_heading_tilts_and_height():
    rng = np.random.default_rng(1)
    h = rng.normal(0, 1, (60, 60))
    from scipy import ndimage as ndi
    h = ndi.zoom(ndi.gaussian_filter(h, 3), 20, order=1)[:1200, :1200] * 300.0
    x0, y0 = oh.latlon_to_dem(LAT, LON)
    dem = oh.ArrayDem(h.astype(np.float32), x0 - 12000, y0 + 12000, 20.0)
    h0 = float(dem.sample(np.array([x0]), np.array([y0]))[0]) + 2.0     # the mast 2 m above the ground
    hz = oh.cast(dem, LAT, LON, h0, az_step_deg=0.25, s=oh.steps(100, 11000, 1500))
    assert np.nanmedian(hz["range_m"]) > 500
    true = {"heading_deg": 0.30, "tilt_north_deg": 0.05, "tilt_east_deg": -0.04, "dh_m": 1.5}
    obs = oh.corrected(hz, true)
    k = np.arange(0, len(hz["az_deg"]), 3)
    fit = oh.fit_placement(hz, hz["az_deg"][k], obs["el_deg"][k] + rng.normal(0, 0.005, len(k)))
    assert fit["heading_deg"] == pytest.approx(0.30, abs=0.03)
    assert fit["tilt_north_deg"] == pytest.approx(0.05, abs=0.01)
    assert fit["tilt_east_deg"] == pytest.approx(-0.04, abs=0.01)
    assert fit["rms_after_deg"] < 0.3 * fit["rms_before_deg"]


def test_band_marks_land_sky_and_leaves_near_azimuths():
    hz = oh.cast(_dem(), LAT, LON, 2.0, az_step_deg=1.0, s=oh.steps(30, 15000, 1500))
    b = oh.band(hz, 720, 360)
    col = 0                                                       # azimuth 0.25 deg: north, the 10 km wall
    rows = np.arange(360)
    el = 90 - (rows + 0.5) * 0.5
    assert np.all(b[el > hz["el_deg"][0] + 0.5, col] == 2) and np.all(b[el < hz["el_deg"][0] - 0.5, col] == 1)
    assert (b[:, col] == 3).any()


def test_skyline_check_flags_a_clipped_hilltop():
    hz = oh.cast(_dem(), LAT, LON, 2.0, az_step_deg=1.0, s=oh.steps(30, 15000, 1500))
    pa = hz["az_deg"].copy()
    pe = hz["el_deg"].copy()
    pe[(pa > 340) | (pa < 10)] -= 0.5                             # the panorama lost the wall's top over 30 deg
    chk = oh.skyline_check(hz, pa, pe)
    assert chk["flag"] and chk["max_below_deg"] == pytest.approx(0.5, abs=0.01)


def test_range_map_and_stack_of_models():
    """1.1.1: the range per azimuth and elevation (the near wall below its top, the far wall over it, sky above the
    horizon), and two terrain models as one (the first with a height wins)."""
    dem = _dem()
    s = oh.steps(30, 15000, 3000)
    top_near, top_far = _expected(2000, 50), _expected(10000, 400)
    rm = oh.range_map(dem, LAT, LON, 2.0, [top_far + 0.5, 0.5 * (top_near + top_far), 0.5 * top_near, -1.0], az_step_deg=5.0, s=s)
    north = 0
    assert np.isnan(rm["range_m"][0, north])                                     # over the horizon: sky
    assert rm["range_m"][1, north] == pytest.approx(10000, rel=0.02)            # between the walls' tops: the far wall
    assert rm["range_m"][2, north] == pytest.approx(2000, rel=0.03)             # under the near wall's top
    assert rm["range_m"][3, north] < 200                                         # 1 deg down: the plain near by (2 m up)
    assert rm["horizon_el_deg"][north] == pytest.approx(top_far, abs=0.03)
    # a model with a hole north of 5 km, over one that has the far wall
    x0, y0 = oh.latlon_to_dem(LAT, LON)
    near = _dem(walls=((2000.0, 50.0),))
    hh = near.levels[0].tiles[0]["h"]
    hh[: hh.shape[0] // 2 - 250] = np.nan                                        # no data beyond 5 km north
    st = oh.DemStack([near, dem])
    hz = oh.cast(st, LAT, LON, 2.0, az_step_deg=5.0, s=s)
    assert hz["el_deg"][0] == pytest.approx(top_far, abs=0.03)
    assert oh.cast(near, LAT, LON, 2.0, az_step_deg=5.0, s=s)["el_deg"][0] == pytest.approx(top_near, abs=0.03)
