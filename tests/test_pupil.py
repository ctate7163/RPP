"""1.2.1 (26 Dec 2026): the entrance pupil (rover_photogrammetry.calib.pupil) and the Navcam joint of cameras whose pupil moves."""

import numpy as np
import pytest

from rover_photogrammetry.calib.pupil import apply_pupil, central_pixels, pupil_of, pupil_shift

E = (0.0104, 0.0, 0.0)


def test_the_shift_along_the_axis():
    assert pupil_shift(0.0, E) == 0.0
    assert pupil_shift(0.02, E) == pytest.approx(0.0104 * 0.02 ** 2 / 6, rel=1e-3)
    assert 1e3 * pupil_shift(np.radians(48.0), E) == pytest.approx(1.32, abs=0.01)
    X = np.array([[0.0, 0.0, 2.0], [1.5, 0.5, 2.0]])
    assert apply_pupil(X, None) is X and apply_pupil(X, (0, 0, 0)) is X
    Y = apply_pupil(X, E)
    assert np.allclose(Y[0], X[0]) and Y[1, 2] < X[1, 2] and np.allclose(Y[:, :2], X[:, :2])
    assert pupil_of({}) is None and pupil_of({"entrance_pupil": {"E_m": [0, 0, 0]}}) is None
    assert pupil_of({"entrance_pupil": {"E_m": [0.01]}}) == (0.01, 0.0, 0.0)


def test_the_pixels_of_a_fixed_center():
    pycolmap = pytest.importorskip("pycolmap")
    cam = pycolmap.Camera(model="THIN_PRISM_FISHEYE", width=5120, height=3840,
                          params=[2957, 2957, 2590, 1944, 0.045, -0.010, 3e-4, 4e-4, 0.004, -0.0066, 0, 0])
    rng = np.random.default_rng(0)
    d = np.c_[rng.uniform(-1.1, 1.1, 400), rng.uniform(-0.8, 0.8, 400), np.ones(400)]
    X = d * (rng.uniform(1.5, 40.0, 400) / np.linalg.norm(d, axis=1))[:, None]
    seen, center = cam.img_from_cam(apply_pupil(X, E)), cam.img_from_cam(X)
    assert np.abs(seen - center).max() > 1.0                                   # what the term is worth close by
    assert np.abs(central_pixels(cam.img_from_cam, X, seen, E) - center).max() < 1e-9
    off = X * (1 + rng.normal(0, 0.01, 400))[:, None]                          # points good to 1 % of their range
    assert np.abs(central_pixels(cam.img_from_cam, off, seen, E) - center).max() < 0.08
    X[0, 2] = -1.0                                                             # behind the camera: left alone
    assert np.allclose(central_pixels(cam.img_from_cam, X, seen, E)[0], seen[0])
