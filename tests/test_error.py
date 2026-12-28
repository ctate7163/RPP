"""The error model's readers and fits (rpp_studies.error.waypoints, colmap, alignment): stations from the waypoint
snapshot, the gate and decorrelation fits, projections.  The physics checks are tests/test_error_model.py."""
import pytest
import numpy as np


def test_error_projection_matches_pycolmap_with_distortion():
    pycolmap = pytest.importorskip("pycolmap")
    from rover_photogrammetry.colmap import project_camera
    rng = np.random.default_rng(3)
    for model, params in [("FULL_OPENCV", [2950, 2951, 2594, 1942, -0.27, 0.1, 1e-4, -2e-4, -0.02, 0.01, 0.002, 0.001]),
                          ("OPENCV", [1000, 1001, 640, 480, -0.1, 0.02, 1e-3, -1e-3]),
                          ("RADIAL", [800, 400, 300, -0.2, 0.05]), ("PINHOLE", [700, 710, 320, 240])]:
        cam = pycolmap.Camera(model=model, width=1280, height=960, params=params)
        for _ in range(5):
            X = np.array([*rng.uniform(-0.5, 0.5, 2), 1.0]) * rng.uniform(1, 10)
            assert np.allclose(project_camera(model, np.array(params, float), X), cam.img_from_cam(X), atol=1e-6)
