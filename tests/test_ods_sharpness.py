"""1.1.0 (Christian, 1 Dec 2026: "Some z34 images are out of focus, so make sure that the rpv mosaicking prefers the
sharper image"): a soft Mastcam-Z frame is rated below its sharp neighbors, whatever the scene's contrast."""
import cv2
import numpy as np

from rover_photogrammetry.ibr import ods


class _Src:
    def __init__(self, name, img):
        self.name, self.img, self.sharpness, self.context = name, img, 1.0, False


def _scene(seed, contrast=1.0):
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.random((600, 800)).astype(np.float32), (0, 0), 0.8)
    return np.clip(128 + contrast * 400 * (g - g.mean()), 0, 255).astype(np.uint8)


def test_focus_ratio_falls_with_defocus_not_contrast():
    a = _scene(1)
    soft = cv2.GaussianBlur(a, (0, 0), 1.5)
    assert ods.focus_ratio(soft) < 0.8 * ods.focus_ratio(a)
    assert abs(ods.focus_ratio(_scene(1, 0.4)) / ods.focus_ratio(a) - 1) < 0.1      # hazier, same focus


def test_rate_sharpness_by_zoom():
    imgs = {f"ZL0_0690_07000000{i}_000RAD_N0000000ZCAM08692_034085A01.png": _scene(i) for i in range(6)}
    names = list(imgs)
    imgs[names[2]] = cv2.GaussianBlur(imgs[names[2]], (0, 0), 1.8)
    srcs = [_Src(n, imgs[n]) for n in names] + [_Src("NLF_0690_x.png", _scene(9))]
    out = ods.rate_sharpness(srcs, reader=lambda s: s.img)
    assert out[names[2]] < 0.7 and all(out[n] > 0.85 for n in names if n != names[2])
    assert srcs[-1].sharpness == 1.0 and "NLF_0690_x.png" not in out                 # the Navcam is not rated
    few = [_Src(n, imgs[n]) for n in names[:2]]
    assert ods.rate_sharpness(few, reader=lambda s: s.img) == {}                      # too few to compare
