"""1.1.0 (Christian, 1 Dec 2026): warn limits set so the good blocks of 30 Nov - 1 Dec pass; the fail limits that
caught real problems stay (Bell Island Large's 2.82 deg pointing scatter)."""
from rpp.sfm.health import DEFAULT_THRESHOLDS as T, _status, camera_model_key
from rpp_studies.calibration.screening import rejudge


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
    assert _status("attitude_residual_p95_deg", 2.82, T) == "fail"      # Bell Island Large
    assert _status("cross_station_fraction", 0.009, T) == "pass"        # Broom Point
    assert _status("cross_station_fraction", 0.004, T) == "fail"


def test_rejudge_uses_camera_limits():
    rep = {"checks": [
        {"section": "camera model", "check": "focal_change_pct", "value": 0.8, "status": "warn", "note": "ZL034_F1"},
        {"section": "camera model", "check": "ray_displacement_max_px", "value": 25.0, "status": "warn", "note": "RL"},
        {"section": "camera model", "check": "focal_change_pct", "value": 0.8, "status": "warn", "note": "NL_T-020"}]}
    v, changed = rejudge(rep)
    assert v == "warn" and len(changed) == 2                               # the Navcam's 0.8 % still warns
