"""1.1.3: the mask model's geometry input (versions 1 to 3), the training options that came with mask v6.2 to v6.5
(gradual unfreezing, every epoch kept, the held-out frames back in training) and the staged run script."""
import math

import numpy as np
import pytest
pytest.importorskip("timm")

from rover_photogrammetry.mask import sun_input as G  # noqa: E402


def test_geometry_versions_and_names():
    assert G.SUN_DIM == 6 and len(G.GEOM_V2_NAMES) == 33 and len(G.GEOM_V3_NAMES) == 42
    assert G.GEOM_V2_NAMES[:6] == G.SUN_NAMES and G.GEOM_V3_NAMES[:33] == G.GEOM_V2_NAMES
    assert G.names_for_version(1) == G.SUN_NAMES and G.names_for_version(3) == G.GEOM_V3_NAMES
    assert G.names_for_version(4) == G.GEOM_V3_NAMES + ("has_focus", "focus_count")       # 1.1.3: the Mastcam-Z focus count
    assert G.names_for_card({"sun_input": True}) == G.SUN_NAMES                    # a v1 card names nothing
    assert G.names_for_card({"sun_input": True, "geometry_names": list(G.GEOM_V3_NAMES)}) == G.GEOM_V3_NAMES
    assert not G.names_for_card({}) and not G.names_for_card(None)


def test_flip_vector_is_an_involution_and_leaves_version_1_alone():
    rng = np.random.default_rng(0)
    v = rng.normal(size=len(G.GEOM_V3_NAMES)).tolist()
    f = G.flip_vector(v, G.GEOM_V3_NAMES)
    assert f != v and G.flip_vector(f, G.GEOM_V3_NAMES) == pytest.approx(v)
    i = G.GEOM_V3_NAMES.index
    assert f[i("sun_ry")] == -v[i("sun_ry")] and f[i("cam_py")] == -v[i("cam_py")]
    assert f[i("left_bogie")] == v[i("right_bogie")] and f[i("right_diff")] == v[i("left_diff")]
    assert f[i("sun_rx")] == v[i("sun_rx")] and f[i("rover_m2020")] == v[i("rover_m2020")]
    v1 = rng.normal(size=6).tolist()
    assert G.flip_vector(v1, G.SUN_NAMES) == v1


def test_name_row_reads_rover_camera_and_zoom_from_the_file_name():
    nav = G.name_row("NLF_0070_0673174064_027RAD_N0032208NCAM00189_0M00LLJ01")
    assert nav["rover_m2020"] == 1 and nav["cam_navcam"] == 1 and nav["has_ifov"] == 1 and nav["rover_msl"] == 0
    z110 = G.name_row("ZR0_0478_0709364394_488RAD_N0261004ZCAM07101_1100LMA01.png")
    z34 = G.name_row("ZR0_0991_0754930127_069RAD_N0470094ZCAM07114_0340LMA02")
    assert z110["cam_mastcam_z"] == 1 and z34["cam_mastcam_z"] == 1 and z110["log_ifov"] < z34["log_ifov"] < nav["log_ifov"]
    assert math.exp(z34["log_ifov"]) / math.exp(z110["log_ifov"]) == pytest.approx(110 / 34, rel=0.05)
    msl = G.name_row("NLA_408775144RAD_F0051576NCAM00346M1")
    assert msl["rover_msl"] == 1 and msl["cam_navcam"] == 1 and msl["rover_m2020"] == 0
    assert G.name_row("FLA_408594407RAD_F0051398FHAZ00304M1")["cam_front_hazcam"] == 1
    assert G.name_row("SIF_0682_0727479600_000RAD_N0322222SRLC08040_0000LMJ01")["cam_watson"] == 1
    assert not any(G.name_row("holiday_photo").values())
    row = G.row_for({"scene": {**G.empty_row(), "has_rover": 1.0}}, "scene.png")
    assert row["has_rover"] == 1.0 and set(G.NAME_NAMES) <= set(row)


def test_rover_frame_sun_from_a_label():
    """Identity rover attitude (rover x north, y east, z down), Sun at azimuth 90 (east), elevation 30: the unit
    vector to the Sun in the rover frame is (0, cos 30, -sin 30)."""
    label = {"SITE_DERIVED_GEOMETRY_PARMS": {"SOLAR_AZIMUTH": 90.0, "SOLAR_ELEVATION": 30.0},
             "GEOMETRIC_CAMERA_MODEL": {"REFERENCE_COORD_SYSTEM_NAME": "ROVER_NAV_FRAME", "MODEL_COMPONENT_1": [0.8, 0.2, -1.9],
                                        "MODEL_COMPONENT_2": [1.0, 0.0, 0.0], "MODEL_COMPONENT_3": [2560.0, 2950.0, 0.0]},
             "ROVER_COORDINATE_SYSTEM": {"ORIGIN_ROTATION_QUATERNION": [1.0, 0.0, 0.0, 0.0]},
             "IMAGE": {"LINE_SAMPLES": 5120}}
    row = G.geometry_row_from_label(label)
    assert row["has_rover"] == 1.0
    assert (row["sun_rx"], row["sun_ry"], row["sun_rz"]) == pytest.approx((0.0, math.cos(math.radians(30)), -0.5), abs=1e-6)
    assert (row["cam_rx"], row["cam_ry"], row["cam_rz"]) == pytest.approx((1.0, 0.0, 0.0))
    assert (row["cam_px"], row["cam_py"], row["cam_pz"]) == pytest.approx((0.4, 0.1, -0.95))
    assert row["has_arm"] == 0.0 and row["has_chassis"] == 0.0
    v3 = G.vector_for_card({"sun_input": True, "geometry_names": list(G.GEOM_V3_NAMES)}, label,
                           stem="NLF_0070_0673174064_027RAD_N0032208NCAM00189_0M00LLJ01")
    assert len(v3) == 42 and v3[G.GEOM_V3_NAMES.index("cam_navcam")] == 1.0
    assert G.vector_for_card({}, label) is None and len(G.vector_for_card({"sun_input": True}, label)) == 6
    assert not G.geometry_row_from_label({})["has_rover"]                        # a label with nothing: zeros, no error
