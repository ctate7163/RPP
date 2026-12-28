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


def test_a_waypoint_without_a_radius_stands_where_its_latitude_says():
    """1.2.1: 96 waypoints from sol 1690 on hold radius -9999; the rover landed kilometers away and the horizon was nonsense."""
    wp = dict(oh.waypoint(3, 2046))
    good = oh.pivot_latlon(wp)
    for r in (-9999.0, -9999, None, 0, ""):
        p = oh.pivot_latlon(dict(wp, radius=r))
        assert abs(p["radius"] - good["radius"]) < 20 and abs(p["h"] - good["h"]) < 1e-9
        assert abs(p["lat"] - good["lat"]) < 1e-8 and abs(p["lon"] - good["lon"]) < 1e-8        # under a millimeter
    late = [f for f in __import__("json").loads((oh.Path(oh.__file__).resolve().parents[1] / "data" / "M20_waypoints.json").read_text(encoding="utf-8"))["features"]
            if float(f["properties"].get("radius") or 0) < 0]
    assert late, "no waypoint without a radius any more: AREOID_RADIUS_M can go"
    for f in late:
        p = oh.pivot_latlon(f["properties"])
        assert abs(p["lat"] - float(f["properties"]["lat"])) < 1e-4 and abs(p["lon"] - float(f["properties"]["lon"])) < 1e-4


def test_how_far_the_terrain_is_known():
    dem = _dem(half=9000.0)
    hh = dem.levels[0].tiles[0]["h"]
    hh[: hh.shape[0] // 2 - 150] = np.nan                                       # nothing known beyond 3 km north
    hz = oh.cast(dem, LAT, LON, 2.0, az_step_deg=5.0, s=oh.steps(30, 15000, 3000))
    assert hz["known_m"][0] == pytest.approx(3000, abs=40)
    assert hz["known_m"][int(180 / 5)] == pytest.approx(9000, rel=0.01)          # the file's end


def _hills(seed=2):
    from scipy import ndimage as ndi
    h = np.random.default_rng(seed).normal(0, 1, (60, 60))
    h = ndi.zoom(ndi.gaussian_filter(h, 2), 20, order=1)[:1200, :1200] * 700.0
    x0, y0 = oh.latlon_to_dem(LAT, LON)
    dem = oh.ArrayDem(h.astype(np.float32), x0 - 12000, y0 + 12000, 20.0)
    h0 = float(dem.sample(np.array([x0]), np.array([y0]))[0]) + 2.0
    return oh.cast(dem, LAT, LON, h0, az_step_deg=0.25, s=oh.steps(100, 11000, 1500))


def test_the_horizon_is_seated_on_a_skyline_with_faults():
    """A third of the skyline is wrong: hills painted over (too low), a slab of sky left standing (too high), unknown."""
    hz = _hills()
    az = (np.arange(1024) + 0.5) * 360 / 1024
    true = {"heading_deg": 0.45, "tilt_north_deg": 0.06, "tilt_east_deg": -0.08, "dh_m": 0.8}
    c = oh.corrected(hz, true)
    line = np.interp(az, c["az_deg"], c["el_deg"], period=360)
    truth = line.copy()
    line[100:230] -= 2.0
    line[500:600] += 4.0
    line[800:900] = np.nan
    s = oh.seat(hz, az, line + np.random.default_rng(0).normal(0, 0.03, len(az)))
    far = s["range_m"] > oh.SEAT_FAR_M
    assert s["ok"] and s["fit"]["heading_deg"] == pytest.approx(0.45, abs=0.11)
    assert np.median(np.abs(s["el_deg"] - truth)[far]) < 0.05 and np.percentile(np.abs(s["el_deg"] - truth)[far], 95) < 0.2
    wrong = oh.seat(hz, az, np.random.default_rng(1).uniform(0, 12, 1024))
    assert not wrong["ok"] and "apart" in wrong["why"]
    few = np.full(1024, np.nan)
    few[:100] = truth[:100]
    assert not oh.seat(hz, az, few)["ok"] and "only" in oh.seat(hz, az, few)["why"]
    assert oh.seat({"az_deg": az, "el_deg": np.full(1024, np.nan), "range_m": np.full(1024, np.nan)}, az, truth)["why"].startswith("no terrain")


def test_the_known_distance_is_seated_with_the_horizon():
    """``known_m`` moves by the same heading as the range.  Turned the other way it passed every test (the audit of 27 Dec 2026)."""
    hz = _hills()
    hz = dict(hz, known_m=np.asarray(hz["range_m"], float) + 100.0)
    az = (np.arange(1024) + 0.5) * 360 / 1024
    c = oh.corrected(hz, {"heading_deg": 1.5, "tilt_north_deg": 0.0, "tilt_east_deg": 0.0, "dh_m": 0.0})
    s = oh.seat(hz, az, np.interp(az, c["az_deg"], c["el_deg"], period=360))
    assert s["ok"] and s["fit"]["heading_deg"] == pytest.approx(1.5, abs=0.11) and np.allclose(s["known_m"] - s["range_m"], 100.0, atol=1e-6)


def test_the_terrain_is_found_once_in_its_order(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(oh, "DEM_ROOTS_FALLBACK", ())
    monkeypatch.delenv("RPP_SCAPES", raising=False)
    monkeypatch.setattr(oh, "_TERRAIN", {})
    assert oh.terrain(tmp_path) is None
    for k, name in enumerate(oh.TERRAIN_FOLDERS):
        d = tmp_path / "dem" / name
        d.mkdir(parents=True)
        np.savez(d / "t.npz", h=np.full((10, 10), 5.0 + k, np.float32))
        (d / "index.json").write_text(json.dumps({"levels": [{"post_m": 1.0, "tiles": [{"file": "t.npz", "x0": 0.0, "y0": 10.0, "dx": 1.0, "dy": -1.0, "shape": [10, 10]}]}]}))
    t = oh.terrain(tmp_path)
    assert t is oh.terrain(tmp_path) and t.sample(np.array([5.0]), np.array([5.0]))[0] == 5.0      # the first folder gives it
    assert "msr_trn_tiles" in t.name and "m2020_trn_tiles" in t.name


def test_far_land_is_seen_where_it_stands_and_only_from_near_enough_when_it_says_so(tmp_path):
    import json
    R = 3394513.0
    la, lo = oh.destination(18.4, 77.3, np.radians(np.arange(280.0, 300.1, 0.25)), 40e3, R)
    crest = {"name": "x", "points": [[float(a), float(b), 600.0] for a, b in zip(np.ravel(la), np.ravel(lo))]}

    def horizon(lat, lon, **more):
        f = tmp_path / f"{len(list(tmp_path.iterdir()))}.json"                          # (each file is read once)
        f.write_text(json.dumps({"crests": [dict(crest, **more)]}), encoding="utf-8")
        a = np.arange(0, 360, 0.25)
        hz = {"az_deg": a, "el_deg": np.full(len(a), -0.5), "range_m": np.full(len(a), 3000.0), "known_m": np.full(len(a), 5000.0),
              "observer": {"lat": lat, "lon": lon, "h": 0.0, "radius_m": R}}
        return oh.with_far_land(hz, f)
    near = horizon(18.4, 77.3)
    k = (near["az_deg"] > 281) & (near["az_deg"] < 299)
    want = np.degrees(np.arctan2((R + 600) * np.cos(40e3 / R) - R, (R + 600) * np.sin(40e3 / R)))
    assert np.allclose(near["el_deg"][k], want, atol=0.01) and np.isinf(near["known_m"][k]).all() and np.allclose(near["range_m"][k], 40e3, rtol=1e-3)
    out = (near["az_deg"] < 279) | (near["az_deg"] > 301)
    assert (near["el_deg"][out] == -0.5).all() and (near["known_m"][out] == 5000.0).all()
    moved = horizon(18.45, 77.3, seen_from=[18.4, 77.3], within_km=2.0)                 # 3 km off
    assert (moved["el_deg"] == -0.5).all() and (moved["known_m"] == 5000.0).all()
    assert np.isinf(horizon(18.41, 77.3, seen_from=[18.4, 77.3], within_km=2.0)["known_m"]).any()
