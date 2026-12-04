"""1.1.1 (4 Dec 2026): single Mastcam-Z images left out of one zoom's joint by the site definitions."""
import json
from importlib import resources

from rpp_studies.calibration import joint as J


def test_an_image_is_left_out_by_its_sites_globs():
    t = {"seitah_overlook": ["ZR0_0121_0677678883_*"]}
    assert J.zcam_image_left_out("seitah_overlook", "ZR0_0121_0677678883_053RAD_N0041250ZCAM08114_100085A03.png", t)
    assert not J.zcam_image_left_out("seitah_overlook", "ZL0_0121_0677678883_053RAD_N0041250ZCAM08114_100085A03.png", t)
    assert not J.zcam_image_left_out("chal_rocks_large", "ZR0_0121_0677678883_053RAD_N0041250ZCAM08114_100085A03.png", t)


def test_the_four_mis_registered_100_mm_right_frames_are_named():
    d = json.loads(resources.files("rpp.data").joinpath("sites.json").read_text(encoding="utf-8"))["sites"]
    globs = {n: s.get("zcam_joint_exclude_images", {}).get("100", []) for n, s in d.items()}
    assert sum(len(g) for g in globs.values()) == 4
    assert all(g.startswith("ZR0_") for v in globs.values() for g in v)          # right eyes only: the left mates fit
