"""The picture of a frame before and after its lens model (rover_photogrammetry.colmap.plot_undistorted_example)."""

import numpy as np
import pytest

pytest.importorskip("matplotlib")


def test_undistort_and_example(tmp_path):
    from rover_photogrammetry.calib import models as M
    from rover_photogrammetry.calib.constrain import camera_at
    from rover_photogrammetry.colmap import plot_undistorted_example, undistort_image
    model, p, _ = camera_at(M.load_camera("N", "L"), T_degC=-20, sol=1000)
    im = np.zeros((240, 320, 3), np.uint8)
    im[::20, :] = 255
    im[:, ::20] = 255
    u = undistort_image(im, model, p, 5120, mask=np.full((240, 320), 255, np.uint8))
    assert u["image"].shape == im.shape and u["mask"].shape == (240, 320) and 60 < u["field_deg"] < 110
    assert u["f_px"] < u["f_in_px"]                                   # fit="width" of a fisheye: a shorter pinhole
    f = plot_undistorted_example(im, model, p, 5120, tmp_path / "u.png", title="t")
    assert f.stat().st_size > 5000
