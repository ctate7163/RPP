"""
Regression against the pre-package pipeline that produced the first scapes (2025).

The expected values were produced once from that code (``src/legacy`` up to 0.85) and stored in
``tests/data/legacy_expected_{ZL0_V3,ZL0_V6,NLF}.npz``: the valid-pixel mask (packed bits), every fourth row
and column of the 16-bit and 8-bit products, the pose reference (X Y Z yaw pitch roll) and the
pinhole K and distortion vector.  Accepted differences: integer products differ by at most one
count (round-to-nearest instead of truncation); K differs at the 1e-5 level (CAHV axis A is
normalized); the XML principal point differed by exactly 0.5 px (pixel-origin convention) and
OpenCV p1/p2 were swapped in the old code.

1.1.5 (23 Dec 2026): the Navcam reference is of the product the tests read now (tests/conftest.py).  It was made with the
same old code (``src/legacy`` as it was in 0.85, before ebd06217), which on that day gave both references stored before,
Mastcam-Z and the earlier Navcam product, bit for bit.  The Mastcam-Z product has a reference for each of its two
calibrations (``conftest.zl0_calibration``): V3.0, which the PDS serves, made the same way, and V6.0, the one stored before.
The attitudes are compared as one rotation: the label's image axes are 90.01 deg apart, the old code and the new share
that 0.01 deg out differently, and yaw and roll make 0.04 deg of it in a frame that looks close to the horizon.
"""
import numpy as np
import pytest

from conftest import NLF, ROOT, ZL0, needs_data, synthetic_waypoints, zl0_calibration

FIXTURES = ROOT / "tests" / "data"
pytestmark = needs_data


@pytest.mark.parametrize("name,img", [("ZL0", ZL0), ("NLF", NLF)], ids=["ZL0", "NLF"])
def test_matches_legacy(name, img):
    from rover_photogrammetry import RPPImage, load_config
    from scipy.spatial.transform import Rotation
    f = FIXTURES / (f"legacy_expected_ZL0_{zl0_calibration()}.npz" if name == "ZL0" else f"legacy_expected_{name}.npz")
    if not f.is_file():
        pytest.skip(f"no 2025 reference for this calibration of {img.name}: {f.name}")
    old = np.load(f)
    # the brightness factors and the selection rules are newer than the legacy code; compare at 1.0 and with the
    # balances the legacy code had (0.99.22 moved the engineering cameras' to red = 1)
    # 1.0.1 and 1.0.2 added three more: the Sun-distance term, the scale (2e5 -> 1.76e5 counts per unit of radiance,
    # 64 -> 51.2 of them per 8-bit count) and the Navcam eyes' own factors.  With these set back as well, today's
    # code gives the 2025 pipeline's pixels to one count (checked on 23 Dec 2026, the first day since then that this
    # test ran: it needs the two PDS products and was skipped on every machine).
    cfg = load_config({"masking": {"infer_mask": False},
                       "radiometry": {"apply_sun_distance": False},
                       "color": {"brightness_by_family": {"N": 1.0, "F": 1.0, "R": 1.0, "Z": 1.0},
                                 "brightness_by_eye": {"NL": 1.0, "NR": 1.0},
                                 "scale_rad_to_int16": 2e5, "scale_int8_to_int16": 64.0,
                                 "white_balance_ecam": [1.1, 1.4, 1.8], "white_balance_hazcam": None},
                       "selection": {"max_boresight_elevation_deg": None, "lmst_window_h": None,
                                     "max_saturated_fraction": None}})
    new = RPPImage(img, cfg, synthetic_waypoints())
    shape = tuple(int(s) for s in old["mask_shape"])
    mask_old = np.unpackbits(old["mask_valid"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    assert np.array_equal(mask_old, new.mask_valid > 0)
    assert int(np.abs(old["image_int16"].astype(int) - new.image_int16[::4, ::4].astype(int)).max()) <= 1
    assert int(np.abs(old["image_int8"].astype(int) - new.image_int8[::4, ::4].astype(int)).max()) <= 1
    ref = old["reference"]
    assert np.allclose(ref[:3], new.reference[1:4], atol=1e-6)                   # position: identical
    turn = Rotation.from_euler("ZYX", ref[3:6], degrees=True).inv() * Rotation.from_euler("ZYX", new.reference[4:7], degrees=True)
    assert np.degrees(turn.magnitude()) < 0.012                                   # attitude, degrees
    if name == "NLF":
        # the legacy Navcam K came from the Metashape XML calibration, which 0.90 no longer ships; the Navcam
        # intrinsics now come from the promoted model (rover_photogrammetry.calib) and are compared in tests/test_calib.py
        return
    assert np.allclose(old["K_cam"], new.intrinsics.K, rtol=2e-5, atol=2e-2)
