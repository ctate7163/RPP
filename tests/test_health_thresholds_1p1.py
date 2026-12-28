"""1.1.0 (Christian, 1 Dec 2026): warn limits set so the good blocks of 30 Nov - 1 Dec pass; the fail limits stay.
1.2.1 (Christian, 23 Dec 2026, "Accept La Orotava and Bell Island and raise the limits"): two fail limits wider, so
these two blocks warn."""
from rover_photogrammetry.sfm.health import DEFAULT_THRESHOLDS as T, _status, camera_model_key


def test_camera_model_keys():
    assert camera_model_key("focal_change_pct", "ZL034_F00630_s0307_ZCAM") == "zcam_focal_change_pct"
    assert camera_model_key("principal_point_change_px", "ZR048_F02070") == "principal_point_change_px"
    assert camera_model_key("principal_point_change_px", "RR (held at the model: too few images)") == \
        "hazcam_principal_point_change_px"
    assert camera_model_key("ray_displacement_max_px", "NL_T-020-017.5") == "ray_displacement_max_px"
    assert camera_model_key("residual_median_px", "ZL034") == "residual_median_px"


def test_good_block_values_pass_and_real_failures_stay():
    assert _status("zcam_focal_change_pct", 1.05, T) == "pass"          # Issole ZL100
    assert _status("focal_change_pct", 1.05, T) == "warn"               # the same on a Navcam would warn
    assert _status("block_rotation_deg", 1.81, T) == "warn"             # Butler Landing heading
    assert _status("attitude_residual_p95_deg", 2.82, T) == "warn"      # Bell Island Large (a fail until 1.2.1)
    assert _status("attitude_residual_p95_deg", 3.363, T) == "fail"     # Witch Hazel Hill
    assert _status("cross_station_fraction", 0.009, T) == "pass"        # Broom Point
    assert _status("cross_station_fraction", 0.0043, T) == "warn"       # La Orotava Crater (a fail until 1.2.1)
    assert _status("cross_station_fraction", 0.0035, T) == "fail"
