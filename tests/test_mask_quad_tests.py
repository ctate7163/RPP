"""The quadrant tests of the mask experiment's run 2 (1.1.0; Christian, 2 Dec 2026): the arithmetic of the comparison
and the experiment's stage list."""


def test_the_sun_vector_and_its_table(tmp_path):
    import math
    from rover_photogrammetry.mask import sun_input as S
    v = S.sun_vector([0.3, 0.2, -0.933], 18.5, 21.0)
    assert len(v) == S.SUN_DIM == 6 and v[0] == 1.0 and v[3] == 0.3
    assert v == S.sun_vector([-0.3, 0.2, -0.933], 18.5, 21.0)                       # a left-right flip changes nothing
    assert v[4] == math.sin(math.radians(18.5)) and v[5] == math.cos(math.radians(21.0))
    assert S.sun_vector(None, 10, 10) == S.NO_SUN and S.sun_vector([0, 0, float("nan")], 1, 1) == S.NO_SUN
    assert S.sun_vector_from_label({}) == S.NO_SUN
    (tmp_path / "g.csv").write_text("name,phase_deg,sun_elevation_deg,sun_cam_x,sun_cam_y,sun_cam_z,error\n"
                                    "a.png,21,18.5,0.3,0.2,-0.933,\nb,,,,,,ValueError\n")
    t = S.sun_table(tmp_path / "g.csv")
    assert list(t) == ["a"] and t["a"] == v
