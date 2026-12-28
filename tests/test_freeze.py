"""The 0.96 freeze driver (rpp_studies.calibration.freeze): its steps in a dry run, the mask gate, the status."""
from __future__ import annotations


def test_seitah_overlook_parallax():
    from rover_photogrammetry.pipeline import load_settings
    assert load_settings(site="seitah_overlook").min_tri_angle_deg == 0.05      # 0.98.23 (was 0.10)
    assert load_settings(site="chal_rocks_large").min_tri_angle_deg == 0.25
