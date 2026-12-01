"""1.1.0: the residuals of error_input/residuals.npz are matched to the native model's points by keypoint index,
always - also when the reconstruction's own point ids happen to be valid ids of the native model."""
from types import SimpleNamespace

import numpy as np

from rpp_studies.error import alignment as EA


def _model():
    # two images, each with two observed keypoints; the native model numbers its points 1, 2 (afresh)
    pts = {1: SimpleNamespace(image_ids=[10, 20], xyz=np.array([0.0, 0, 5]), track_length=2),
           2: SimpleNamespace(image_ids=[10, 20], xyz=np.array([1.0, 0, 5]), track_length=2)}
    ims = {10: SimpleNamespace(name="NLF_a.png", station="s1", center=np.zeros(3), point3D_ids=[2, 1]),
           20: SimpleNamespace(name="NRF_a.png", station="s2", center=np.array([0.4, 0, 0]), point3D_ids=[1, 2])}
    return SimpleNamespace(points=pts, images=ims)


def test_rows_go_to_the_points_their_keypoints_observe():
    m = _model()
    # the reconstruction's ids are 1 and 2 as well, but in the other order: the old test took them as native ids
    res = {"residual_native_px": np.array([0.1, 0.2, 0.3, 0.4]), "image_id": np.array([10, 10, 20, 20]),
           "point3D_id": np.array([1, 2, 1, 2]), "point2D_idx": np.array([3, 7, 0, 5])}
    al = SimpleNamespace(model=m, residuals=res, images={"NLF_a.png": {"instrument": "NL"}, "NRF_a.png": {"instrument": "NR"}})
    o = EA._observations(al)
    # image 10's keypoints 3 and 7 are its observed keypoints 0 and 1 -> points 2 and 1; image 20's 0, 5 -> 1, 2
    assert o["point"].tolist() == [2, 1, 1, 2]
    assert o["cross"].all()
