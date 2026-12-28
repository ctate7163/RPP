"""1.1.0 (Christian, 2 Dec 2026: "discrepancies are a gold mine"): the left ODS eye looks from beside the pivot."""
import numpy as np
import pytest


def test_the_left_eye_is_read_where_it_shows_a_point():
    """1.1.0 (the frames against the model through their cameras, Van Zyl): the disc took the left eye's color of each
    direction from the pivot, but the eye looks from ipd / 2 beside it - the land stood 3.2 cm / range off."""
    from rover_photogrammetry.ibr import ods
    from rover_photogrammetry.ibr.station_mesh import eye_azimuth_shift_deg
    from rover_photogrammetry.ibr.station_mesh import eye_directions
    P = np.zeros(3)
    up, north, east = np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])
    ipd = 0.064
    W, H = 36000, 18001                                     # 0.01 deg columns; row 9000 is the horizon (el 0)
    for phi, rng, el in ((30.0, 4.0, -20.0), (200.0, 15.0, -5.0), (310.0, 60.0, 0.0)):
        a, e = np.radians(phi), np.radians(el)
        X = P + rng * (np.cos(e) * (np.sin(a) * east + np.cos(a) * north) + np.sin(e) * up)
        az_eye = phi + float(eye_azimuth_shift_deg(np.array([rng]), -ipd / 2)[0])
        col = int(np.floor(az_eye / 360.0 * W))
        row = int(round((90.0 - el) / 180.0 * H - 0.5))
        o, d = ods.ods_rays(W, H, (row, row + 1), P, ipd, "left", up, north, east)
        o, d = o[col], d[col]
        miss = np.linalg.norm(np.cross(X - o, d))           # the point's distance from the eye's ray
        assert miss < rng * np.radians(0.012), (phi, rng, miss)
        d0 = (X - P) / rng                                  # the same through the direction helper
        d1 = eye_directions(d0[None], np.array([rng]), -ipd / 2, up, north, east)[0]
        assert np.degrees(np.arctan2(d1 @ east, d1 @ north)) % 360.0 == pytest.approx(az_eye % 360.0, abs=1e-6)
    assert eye_azimuth_shift_deg(np.array([np.inf, 0.0, np.nan]), -0.032).tolist() == [0.0, 0.0, 0.0]


def test_the_model_check_fades_the_terrain_at_its_own_radius(tmp_path):
    """3 Dec 2026: the check faded every terrain at 18-20 m; a 1.1.0 terrain (40 m, shell from 35 m) left 20-35 m
    undrawn in the check (Sol0461: 397 square degrees "not drawn", holes 1.3 %) though the model had it."""
    import json
    from rover_photogrammetry.ibr.model_check import terrain_fade
    (tmp_path / "S_station_scape_terrain.json").write_text(json.dumps({"radius_m": 40.0}))
    assert terrain_fade(tmp_path, "S") == pytest.approx((36.0, 40.0))
    (tmp_path / "S_station_scape_terrain.json").write_text(json.dumps({"radius_m": 20.0}))
    assert terrain_fade(tmp_path, "S") == pytest.approx((18.0, 20.0))
    assert terrain_fade(tmp_path, "T") == pytest.approx((36.0, 40.0))     # no record: station_mesh.FADE_M


def test_bilinear_texture_sampling_reads_between_texels_and_skips_unpainted_ones():
    """3 Dec 2026: the renders read the texture between texel centers; a black (unpainted) texel is left out."""
    import numpy as np
    from rover_photogrammetry.ibr.model_check import sample_texture
    tex = np.zeros((2, 4, 3), np.uint8)
    tex[:, 0] = 100
    tex[:, 1] = 200                    # columns 2 and 3 unpainted
    uv = np.array([[0.25, 0.5],        # between the centers of columns 0 and 1
                   [0.125, 0.5],       # on column 0's center
                   [0.375, 0.5]])      # on column 1's center
    c = sample_texture(tex, uv, bilinear=True)
    assert c[0, 0] == pytest.approx(150.0)
    assert c[1, 0] == pytest.approx(100.0)
    assert c[2, 0] == pytest.approx(200.0)
    # by column 1's right edge, column 2 is black: only column 1 counts
    assert sample_texture(tex, np.array([[0.49, 0.5]]), bilinear=True)[0, 0] == pytest.approx(200.0)
    # nearest is as before
    assert sample_texture(tex, uv, bilinear=False)[:, 0].tolist() == [200.0, 100.0, 200.0]
